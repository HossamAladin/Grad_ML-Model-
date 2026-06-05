"""
=============================================================================
ENTITY SCHEMA & VOCABULARY BANKS  (extended)
=============================================================================

CHANGES vs previous version
----------------------------
CR6 — "solo" removed from TRAVEL_TYPES.  It remains only in GROUP_SIZES
       ["implied"] so templates using {TYP} never produce ambiguous
       "solo" → TRAVEL_TYPE annotations.  TRAVEL_TYPES now contains
       "solo travel" as a distinct string for that semantic.

Vocabulary banks extended:
  - LOCATIONS:  city +15, country +8, region +8   (~100 total)
  - DURATIONS:  added "overnight", "long weekend", "a month"
  - BUDGETS:    added more currency ranges and per-person phrasings
  - GROUP_SIZES: added "a solo traveler", "two couples", "a small group"
  - ACTIVITIES: +12 entries
  - TRAVEL_TYPES: +4 entries (removed "solo", added "solo travel", etc.)
  - DATES: added "next week", "this fall", "over the holidays", etc.
=============================================================================
"""

# ---------------------------------------------------------------------------
# LOCATIONS
# ---------------------------------------------------------------------------

LOCATIONS = {
    "city": [
        # Europe
        "Paris", "Rome", "Barcelona", "London", "Amsterdam", "Prague",
        "Vienna", "Lisbon", "Athens", "Budapest", "Santorini", "Florence",
        "Venice", "Zurich", "Copenhagen", "Dublin", "Reykjavik", "Havana",
        "Edinburgh", "Porto", "Seville", "Bruges", "Tallinn", "Riga",
        "Ljubljana", "Valletta", "Nicosia", "Dubrovnik", "Split", "Kotor",
        # Middle East & Africa
        "Dubai", "Istanbul", "Cairo", "Marrakech", "Petra", "Muscat",
        "Doha", "Tel Aviv", "Beirut", "Nairobi", "Cape Town", "Tangier",
        # Asia
        "Tokyo", "Kyoto", "Seoul", "Bangkok", "Bali", "Siem Reap",
        "Hanoi", "Ho Chi Minh City", "Singapore", "Kuala Lumpur",
        "Mumbai", "Jaipur", "Colombo", "Tbilisi", "Kathmandu", "Luang Prabang",
        # Americas
        "New York", "Cancun", "Rio de Janeiro", "Buenos Aires",
        "Mexico City", "Cartagena", "Medellín", "Bogotá", "Lima",
        "Cusco", "La Paz", "Santiago",
        # Oceania
        "Sydney", "Melbourne", "Auckland", "Queenstown",
    ],
    "country": [
        "Italy", "France", "Japan", "Spain", "Greece", "Morocco",
        "Turkey", "Thailand", "Portugal", "Croatia", "Switzerland",
        "Egypt", "India", "Mexico", "Colombia", "Iceland", "New Zealand",
        "Vietnam", "Georgia", "Jordan", "Sri Lanka", "Peru", "Indonesia",
        "Malaysia", "Nepal", "South Africa", "Argentina", "Costa Rica",
        "Cambodia", "Laos",
    ],
    "region": [
        "Tuscany", "Amalfi Coast", "Scottish Highlands", "Provence",
        "Cappadocia", "Patagonia", "the Alps", "the Dolomites",
        "the Algarve", "the Azores", "the Faroe Islands",
        "the Cotswolds", "Bora Bora", "the Maldives",
        "Southeast Asia", "Central America", "Eastern Europe",
        "the Pacific Islands", "Sub-Saharan Africa", "Scandinavia",
        "the Balkans", "the Caucasus",
    ],
}

# ---------------------------------------------------------------------------
# DURATIONS
# ---------------------------------------------------------------------------

DURATIONS = {
    "days": [
        ("2", "days"), ("3", "days"), ("4", "days"), ("5", "days"),
        ("6", "days"), ("7", "days"), ("8", "days"), ("9", "days"),
        ("10", "days"), ("12", "days"), ("14", "days"),
    ],
    "nights": [
        ("2", "nights"), ("3", "nights"), ("4", "nights"), ("5", "nights"),
        ("6", "nights"), ("7", "nights"), ("9", "nights"), ("10", "nights"),
        ("12", "nights"),
    ],
    "weeks": [
        ("1", "week"), ("2", "weeks"), ("3", "weeks"), ("4", "weeks"),
    ],
    "shorthand": [
        ("a", "week"), ("a", "weekend"), ("a", "fortnight"),
        ("a", "long weekend"), ("a", "month"),
        ("an", "overnight"),
    ],
}

# ---------------------------------------------------------------------------
# BUDGETS
# ---------------------------------------------------------------------------

BUDGETS = {
    "usd": [
        ("300", "dollars"), ("500", "dollars"), ("700", "dollars"),
        ("800", "dollars"), ("1000", "dollars"), ("1200", "dollars"),
        ("1500", "dollars"), ("2000", "dollars"), ("2500", "dollars"),
        ("3000", "dollars"), ("4000", "dollars"), ("5000", "dollars"),
        ("500", "USD"), ("1000", "USD"), ("1500", "USD"),
        ("2000", "USD"), ("3000", "USD"), ("5000", "USD"),
        ("500", "$"), ("1000", "$"), ("1500", "$"), ("2000", "$"), ("3000", "$"),
    ],
    "eur": [
        ("400", "euros"), ("600", "euros"), ("800", "euros"),
        ("1000", "euros"), ("1200", "euros"), ("1500", "euros"),
        ("2000", "euros"), ("2500", "euros"), ("3000", "euros"),
        ("5000", "euros"),
    ],
    "gbp": [
        ("400", "pounds"), ("600", "pounds"), ("800", "pounds"),
        ("1000", "pounds"), ("1500", "pounds"), ("2000", "pounds"),
        ("3000", "pounds"),
    ],
    "vague": [
        ("low", "budget"), ("tight", "budget"), ("shoestring", "budget"),
        ("medium", "budget"), ("moderate", "budget"), ("flexible", "budget"),
        ("unlimited", "budget"), ("generous", "budget"),
    ],
}

# ---------------------------------------------------------------------------
# GROUP SIZES
# NOTE: "solo" is ONLY here, NOT in TRAVEL_TYPES (fixes CR6 ambiguity)
# ---------------------------------------------------------------------------

GROUP_SIZES = {
    "numeric": [
        ("2", "people"), ("3", "people"), ("4", "people"),
        ("5", "people"), ("6", "people"), ("8", "people"),
        ("2", "persons"), ("3", "persons"),
        ("2", "travelers"), ("3", "travelers"), ("4", "travelers"),
        ("a", "couple"), ("a", "family"), ("a", "group"),
        ("a", "small group"), ("two", "couples"),
        ("a", "group of friends"),
    ],
    "implied": [
        # single-token forms
        ("solo",),      # → GROUP_SIZE (not TRAVEL_TYPE)
        ("alone",),
        # multi-token forms
        ("by myself",),
        ("just me",),
        ("on my own",),
        ("a solo traveler",),
    ],
}

# ---------------------------------------------------------------------------
# TRAVEL TYPES
# "solo" REMOVED — use "solo travel" or GROUP_SIZE slot instead
# ---------------------------------------------------------------------------

TRAVEL_TYPES = [
    "honeymoon", "romantic", "adventure", "backpacking",
    "luxury", "budget-friendly", "family", "business",
    "cultural", "historical", "food", "beach", "hiking",
    "nature", "nightlife", "shopping", "wellness", "eco",
    "road trip", "cruise", "solo travel", "educational",
    "spiritual", "volunteer", "photography",
]

# ---------------------------------------------------------------------------
# ACTIVITIES
# ---------------------------------------------------------------------------

ACTIVITIES = [
    "museums", "hiking", "beaches", "snorkeling", "diving",
    "nightlife", "shopping", "food tours", "cooking classes",
    "local markets", "photography", "safaris", "skiing",
    "cycling", "concerts", "festivals", "camping", "kayaking",
    "wine tasting", "sightseeing", "boat tours", "temples",
    "art galleries", "street food", "rock climbing", "yoga",
    "spa", "hot springs", "camel riding", "paragliding",
    "surfing", "horse riding", "zip-lining", "bungee jumping",
    "whale watching", "bird watching", "monastery visits",
    "vineyard tours", "archaeological sites",
]

# ---------------------------------------------------------------------------
# DATES
# ---------------------------------------------------------------------------

DATES = {
    "months": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ],
    "seasons": ["summer", "winter", "spring", "fall", "autumn"],
    "relative": [
        "next month", "this summer", "next year", "in December",
        "during Christmas", "over Easter", "this winter",
        "next spring", "in the spring", "next week",
        "this fall", "over the holidays", "in the new year",
        "during spring break", "over Thanksgiving",
    ],
    # "explicit" removed: resolve_date() builds "in {month}" from the
    # months pool at runtime, making this list a duplicate source.
}

# ---------------------------------------------------------------------------
# TRAVEL DOMAIN → ENTITY PROFILES
# ---------------------------------------------------------------------------

DOMAIN_PROFILES = {
    "honeymoon": {
        "required":      ["LOCATION", "TRAVEL_TYPE"],
        "common":        ["DURATION", "BUDGET", "ACTIVITY"],
        "travel_types":  ["honeymoon", "romantic"],
        "activities":    ["beaches", "spa", "wine tasting", "boat tours", "nightlife"],
        "locations":     ["Paris", "Santorini", "Bali", "the Maldives", "Venice", "Rome"],
    },
    "budget": {
        "required":      ["BUDGET", "TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION", "ACTIVITY"],
        "travel_types":  ["budget", "backpacking"],
        "activities":    ["local markets", "street food", "hiking", "sightseeing"],
        "locations":     ["Bangkok", "Vietnam", "Marrakech", "Prague", "Tbilisi", "Lisbon"],
    },
    "luxury": {
        "required":      ["TRAVEL_TYPE", "BUDGET"],
        "common":        ["LOCATION", "DURATION", "GROUP_SIZE"],
        "travel_types":  ["luxury"],
        "activities":    ["spa", "boat tours", "wine tasting", "hot springs"],
        "locations":     ["Dubai", "the Maldives", "Paris", "Zurich", "Santorini", "Monaco"],
    },
    "adventure": {
        "required":      ["TRAVEL_TYPE", "ACTIVITY"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["adventure", "hiking", "eco"],
        "activities":    ["hiking", "rock climbing", "kayaking", "skiing", "paragliding", "camping", "bungee jumping"],
        "locations":     ["Patagonia", "New Zealand", "Iceland", "the Dolomites", "Peru", "Nepal"],
    },
    "family": {
        "required":      ["GROUP_SIZE", "TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION", "BUDGET", "ACTIVITY"],
        "travel_types":  ["family"],
        "activities":    ["beaches", "sightseeing", "local markets", "museums"],
        "locations":     ["Barcelona", "Tokyo", "Sydney", "Cancun", "Orlando", "Singapore"],
    },
    "solo": {
        "required":      ["TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION", "BUDGET", "ACTIVITY"],
        "travel_types":  ["solo travel", "backpacking"],
        "activities":    ["hiking", "photography", "local markets", "museums"],
        "locations":     ["Tokyo", "Seoul", "Amsterdam", "Lisbon", "Tbilisi", "Medellín"],
    },
    "food": {
        "required":      ["ACTIVITY", "TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["food"],
        "activities":    ["food tours", "cooking classes", "local markets", "street food", "wine tasting"],
        "locations":     ["Italy", "Japan", "France", "Mexico", "India", "Thailand", "Peru"],
    },
    "cultural": {
        "required":      ["TRAVEL_TYPE", "ACTIVITY"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["cultural", "historical", "educational"],
        "activities":    ["museums", "temples", "art galleries", "festivals", "sightseeing", "archaeological sites"],
        "locations":     ["Rome", "Athens", "Cairo", "Kyoto", "Istanbul", "Petra", "Jaipur"],
    },
    "beach": {
        "required":      ["ACTIVITY", "LOCATION"],
        "common":        ["DURATION", "BUDGET", "TRAVEL_TYPE"],
        "travel_types":  ["beach", "wellness"],
        "activities":    ["beaches", "snorkeling", "diving", "boat tours", "surfing"],
        "locations":     ["Bali", "the Maldives", "Santorini", "Cancun", "Bora Bora", "the Algarve", "Colombo"],
    },
    "nature": {
        "required":      ["TRAVEL_TYPE", "ACTIVITY"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["nature", "eco"],
        "activities":    ["hiking", "camping", "safaris", "kayaking", "photography", "bird watching", "whale watching"],
        "locations":     ["New Zealand", "Costa Rica", "Iceland", "the Faroe Islands", "Patagonia", "Kenya"],
    },
    "nightlife": {
        "required":      ["ACTIVITY", "TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["nightlife"],
        "activities":    ["nightlife", "concerts", "festivals"],
        "locations":     ["Bangkok", "Amsterdam", "Barcelona", "Rio de Janeiro", "Beirut", "Seoul"],
    },
    "historical": {
        "required":      ["TRAVEL_TYPE", "ACTIVITY"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["historical", "cultural"],
        "activities":    ["museums", "temples", "sightseeing", "art galleries", "archaeological sites"],
        "locations":     ["Rome", "Athens", "Cairo", "Petra", "Istanbul", "Kyoto", "Jaipur"],
    },
    "hiking": {
        "required":      ["ACTIVITY", "TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["hiking", "adventure"],
        "activities":    ["hiking", "camping", "rock climbing", "photography"],
        "locations":     ["the Alps", "the Dolomites", "Patagonia", "Iceland", "Peru", "Nepal", "New Zealand"],
    },
    "business": {
        "required":      ["TRAVEL_TYPE", "LOCATION"],
        "common":        ["DURATION", "DATE", "BUDGET"],
        "travel_types":  ["business"],
        "activities":    ["sightseeing"],
        "locations":     ["London", "New York", "Dubai", "Singapore", "Tokyo", "Zurich"],
    },
    "shopping": {
        "required":      ["ACTIVITY"],
        "common":        ["LOCATION", "DURATION", "BUDGET"],
        "travel_types":  ["shopping"],
        "activities":    ["shopping", "local markets"],
        "locations":     ["Dubai", "Tokyo", "Milan", "New York", "Paris", "Istanbul", "Seoul"],
    },
    "backpacking": {
        "required":      ["TRAVEL_TYPE", "BUDGET"],
        "common":        ["LOCATION", "DURATION", "ACTIVITY"],
        "travel_types":  ["backpacking"],
        "activities":    ["hiking", "local markets", "street food"],
        "locations":     ["Southeast Asia", "Central America", "Eastern Europe", "Morocco", "the Balkans"],
    },
    "wellness": {
        "required":      ["TRAVEL_TYPE", "ACTIVITY"],
        "common":        ["LOCATION", "DURATION", "BUDGET"],
        "travel_types":  ["wellness"],
        "activities":    ["spa", "yoga", "hot springs"],
        "locations":     ["Bali", "Thailand", "Iceland", "Switzerland", "Japan", "Sri Lanka"],
    },
    "photography": {
        "required":      ["TRAVEL_TYPE", "ACTIVITY"],
        "common":        ["LOCATION", "DURATION"],
        "travel_types":  ["photography"],
        "activities":    ["photography", "sightseeing", "safaris"],
        "locations":     ["Iceland", "Cappadocia", "Patagonia", "the Faroe Islands", "Tokyo", "Morocco"],
    },
    "cruise": {
        "required":      ["TRAVEL_TYPE"],
        "common":        ["LOCATION", "DURATION", "BUDGET", "GROUP_SIZE"],
        "travel_types":  ["cruise"],
        "activities":    ["sightseeing", "beaches", "snorkeling"],
        "locations":     ["the Mediterranean", "the Caribbean", "Scandinavia", "Southeast Asia"],
    },
}

# ---------------------------------------------------------------------------
# COMPLEXITY TIERS
# ---------------------------------------------------------------------------

COMPLEXITY_TIERS = {
    "simple":  {"min_entities": 1, "max_entities": 2, "weight": 0.30},
    "medium":  {"min_entities": 3, "max_entities": 4, "weight": 0.50},
    "complex": {"min_entities": 5, "max_entities": 7, "weight": 0.20},
}
